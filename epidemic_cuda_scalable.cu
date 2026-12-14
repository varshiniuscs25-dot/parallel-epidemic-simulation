
// Include required header files
#include <iostream>
#include <vector>
#include <fstream>
#include <sstream>
#include <string>
#include <cstdint>
#include <chrono>
#include <iomanip>
#include <cuda_runtime.h>

using namespace std;

// STEP 1: Define a macro to check CUDA errors

#define CUDA_CHECK(call)                                      \
do {                                                          \
    cudaError_t error = call;                                 \
    if (error != cudaSuccess) {                               \
        cerr << "CUDA Error: "                                \
             << cudaGetErrorString(error) << endl;             \
        return 1;                                             \
    }                                                         \
} while (0)

// STEP 2: Generate deterministic random values
// This function uses the same logic as our OpenMP implementation.

__host__ __device__
double random_value(int person, int day, int contact, int stream) {

    uint32_t x = 42u;

    x ^= static_cast<uint32_t>(person) * 0x9E3779B9u;
    x ^= static_cast<uint32_t>(day) * 0x85EBCA6Bu;
    x ^= static_cast<uint32_t>(contact) * 0xC2B2AE35u;
    x ^= static_cast<uint32_t>(stream) * 0x27D4EB2Fu;

    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;

    return static_cast<double>(x) / 4294967296.0;
}

// STEP 3: CUDA kernel for epidemic propagation
// Each GPU thread processes one individual.

__global__
void epidemic_kernel(
    const int* current_status,
    int* next_status,
    const int* contacts,
    int population,
    int contacts_per_person,
    double infection_probability,
    double recovery_probability,
    int day
) {

    // Calculate the individual assigned to the GPU thread

    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Ignore threads outside the population range

    if (i >= population)
        return;

    // CASE 1: Individual is Susceptible

    if (current_status[i] == 0) {

        bool infected = false;

        // Check all ten contacts

        for (int j = 0; j < contacts_per_person; j++) {

            int contact = contacts[i * contacts_per_person + j];

            // Check whether the contact is infected

            if (current_status[contact] == 1) {

                double probability = random_value(i, day, j, 1);

                // Check whether infection occurs

                if (probability < infection_probability) {
                    infected = true;
                    break;
                }
            }
        }

        next_status[i] = infected ? 1 : 0;
    }

    // CASE 2: Individual is Infected

    else if (current_status[i] == 1) {

        double probability = random_value(i, day, 10, 2);

        // Determine whether the individual recovers

        next_status[i] =
            (probability < recovery_probability) ? 2 : 1;
    }

    // CASE 3: Individual is Recovered

    else {

        // Recovered individuals remain recovered

        next_status[i] = 2;
    }
}

// STEP 4: CUDA kernel for counting SIR categories
// GPU threads count susceptible, infected and recovered individuals.

__global__
void count_kernel(
    const int* status,
    int* counts,
    int population
) {

    // Calculate the individual assigned to this thread

    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= population)
        return;

    // Count each health category using atomic operations

    if (status[i] == 0) {
        atomicAdd(&counts[0], 1);
    }

    else if (status[i] == 1) {
        atomicAdd(&counts[1], 1);
    }

    else {
        atomicAdd(&counts[2], 1);
    }
}

int main(int argc, char* argv[]) {

    // STEP 5: Read population size from command-line arguments

    if (argc < 2) {
        cout << "Usage: ./epidemic_cuda_scalable population"
             << endl;
        return 1;
    }

    const int population = stoi(argv[1]);

    // STEP 6: Define epidemic simulation parameters

    const int initial_infected = 100;
    const int simulation_days = 30;
    const int contacts_per_person = 10;

    const double infection_probability = 0.05;
    const double recovery_probability = 0.10;

    // Validate population size

    if (population <= initial_infected) {
        cerr << "Invalid population size!" << endl;
        return 1;
    }

    // STEP 7: Select the first NVIDIA GPU

    CUDA_CHECK(cudaSetDevice(0));

    cudaDeviceProp device_properties;

    CUDA_CHECK(cudaGetDeviceProperties(&device_properties, 0));

    cout << "GPU DEVICE: "
         << device_properties.name << endl;

    // STEP 8: Initialize the population on the CPU

    vector<int> host_status(population, 0);

    // Initially infect the first 100 individuals

    for (int i = 0; i < initial_infected; i++) {
        host_status[i] = 1;
    }

    // STEP 9: Read the corresponding contact network

    string contact_filename =
        "contacts_" + to_string(population) + ".csv";

    ifstream file(contact_filename);

    if (!file.is_open()) {
        cerr << "Error: " << contact_filename
             << " not found!" << endl;
        return 1;
    }

    // Create a flattened contact array

    vector<int> host_contacts(
        population * contacts_per_person
    );

    string line;

    // Skip CSV header

    getline(file, line);

    // Read contact information for every individual

    for (int i = 0; i < population; i++) {

        if (!getline(file, line)) {
            cerr << "Incomplete contact data!" << endl;
            return 1;
        }

        stringstream ss(line);
        string value;

        // Skip Person_ID column

        getline(ss, value, ',');

        // Read ten contact IDs

        for (int j = 0; j < contacts_per_person; j++) {

            if (!getline(ss, value, ',')) {
                cerr << "Missing contact entry!" << endl;
                return 1;
            }

            int contact = stoi(value);

            if (contact < 0 || contact >= population) {
                cerr << "Invalid contact ID!" << endl;
                return 1;
            }

            host_contacts[i * contacts_per_person + j] = contact;
        }
    }

    file.close();

    // STEP 10: Create the GPU output filename

    string output_filename =
        "cuda_results_" + to_string(population) + ".csv";

    // STEP 11: Allocate GPU memory

    int *device_current_status;
    int *device_next_status;
    int *device_contacts;
    int *device_counts;

    auto total_start = chrono::high_resolution_clock::now();

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&device_current_status),
        population * sizeof(int)
    ));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&device_next_status),
        population * sizeof(int)
    ));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&device_contacts),
        population * contacts_per_person * sizeof(int)
    ));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&device_counts),
        3 * sizeof(int)
    ));

    // STEP 12: Transfer initial data from CPU to GPU

    CUDA_CHECK(cudaMemcpy(
        device_current_status,
        host_status.data(),
        population * sizeof(int),
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        device_contacts,
        host_contacts.data(),
        population * contacts_per_person * sizeof(int),
        cudaMemcpyHostToDevice
    ));

    // STEP 13: Configure CUDA threads and blocks

    const int threads_per_block = 256;

    const int blocks_per_grid =
        (population + threads_per_block - 1)
        / threads_per_block;

    cout << "\nCUDA CONFIGURATION\n";
    cout << "Population: " << population << endl;
    cout << "Threads per block: " << threads_per_block << endl;
    cout << "Blocks per grid: " << blocks_per_grid << endl;

    // STEP 14: Create output CSV file

    ofstream result_file(output_filename);

    result_file << "Day,Susceptible,Infected,Recovered\n";

    // Record initial population distribution

    int initial_counts[3] = {
        population - initial_infected,
        initial_infected,
        0
    };

    result_file << "0,"
                << initial_counts[0] << ","
                << initial_counts[1] << ","
                << initial_counts[2] << "\n";

    int final_counts[3] = {
        initial_counts[0],
        initial_counts[1],
        initial_counts[2]
    };

    // STEP 15: Start measuring simulation loop time

    auto simulation_start = chrono::high_resolution_clock::now();

    // STEP 16: Execute epidemic propagation for 30 days

    for (int day = 1; day <= simulation_days; day++) {

        // Launch the epidemic propagation kernel

        epidemic_kernel<<<blocks_per_grid, threads_per_block>>>(
            device_current_status,
            device_next_status,
            device_contacts,
            population,
            contacts_per_person,
            infection_probability,
            recovery_probability,
            day
        );

        // Check kernel launch status

        CUDA_CHECK(cudaGetLastError());

        // Ensure epidemic calculations are completed

        CUDA_CHECK(cudaDeviceSynchronize());

        // Swap current and next-day status arrays

        int* temp = device_current_status;
        device_current_status = device_next_status;
        device_next_status = temp;

        // STEP 17: Reset GPU population counters

        CUDA_CHECK(cudaMemset(
            device_counts,
            0,
            3 * sizeof(int)
        ));

        // STEP 18: Count SIR categories directly on GPU

        count_kernel<<<blocks_per_grid, threads_per_block>>>(
            device_current_status,
            device_counts,
            population
        );

        CUDA_CHECK(cudaGetLastError());

        // Wait for GPU counting to finish

        CUDA_CHECK(cudaDeviceSynchronize());

        // STEP 19: Transfer only three population counts to CPU

        CUDA_CHECK(cudaMemcpy(
            final_counts,
            device_counts,
            3 * sizeof(int),
            cudaMemcpyDeviceToHost
        ));

        // STEP 20: Save daily epidemic results

        result_file << day << ","
                    << final_counts[0] << ","
                    << final_counts[1] << ","
                    << final_counts[2] << "\n";
    }

    // STEP 21: Calculate simulation loop time

    auto simulation_end = chrono::high_resolution_clock::now();

    double simulation_time =
        chrono::duration<double>(
            simulation_end - simulation_start
        ).count();

    result_file.close();

    // STEP 22: Calculate complete application execution time

    auto total_end = chrono::high_resolution_clock::now();

    double total_time =
        chrono::duration<double>(
            total_end - total_start
        ).count();

    // STEP 23: Display final epidemic results

    cout << "\nSCALABLE CUDA SIMULATION COMPLETED\n";
    cout << "----------------------------------\n";

    cout << "Population: " << population << endl;
    cout << "Simulation Days: " << simulation_days << endl;

    cout << "Final Susceptible: " << final_counts[0] << endl;
    cout << "Final Infected: " << final_counts[1] << endl;
    cout << "Final Recovered: " << final_counts[2] << endl;

    cout << fixed << setprecision(6);

    cout << "Simulation Loop Time: "
         << simulation_time << " seconds" << endl;

    cout << "Total GPU Execution Time: "
         << total_time << " seconds" << endl;

    cout << "Results File: " << output_filename << endl;

    // STEP 24: Release allocated GPU memory

    CUDA_CHECK(cudaFree(device_current_status));
    CUDA_CHECK(cudaFree(device_next_status));
    CUDA_CHECK(cudaFree(device_contacts));
    CUDA_CHECK(cudaFree(device_counts));

    return 0;
}

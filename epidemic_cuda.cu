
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

// Define a macro to check CUDA operation errors

#define CUDA_CHECK(call)                                      \
do {                                                          \
    cudaError_t error = call;                                 \
    if (error != cudaSuccess) {                               \
        cerr << "CUDA Error: "                                \
             << cudaGetErrorString(error) << endl;             \
        return 1;                                             \
    }                                                         \
} while (0)

// STEP 1: Generate deterministic random values
// This function uses the same logic as our OpenMP implementation.
// It is callable from both CPU and GPU code.

__host__ __device__
double random_value(int person, int day, int contact, int stream) {

    uint32_t x = 42u;

    x ^= static_cast<uint32_t>(person) * 0x9E3779B9u;
    x ^= static_cast<uint32_t>(day) * 0x85EBCA6Bu;
    x ^= static_cast<uint32_t>(contact) * 0xC2B2AE35u;
    x ^= static_cast<uint32_t>(stream) * 0x27D4EB2Fu;

    // Apply integer mixing operations

    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;

    // Convert the generated value into a number between 0 and 1

    return static_cast<double>(x) / 4294967296.0;
}

// STEP 2: Create the CUDA kernel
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

    // Calculate the individual assigned to this GPU thread

    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Ignore threads that exceed the population size

    if (i >= population)
        return;

    // CASE 1: Individual is Susceptible

    if (current_status[i] == 0) {

        bool infected = false;

        // Check all contacts of this individual

        for (int j = 0; j < contacts_per_person; j++) {

            // Retrieve the contact ID from the contact network

            int contact = contacts[i * contacts_per_person + j];

            // Check whether the contact is infected

            if (current_status[contact] == 1) {

                // Generate the infection probability value

                double probability = random_value(i, day, j, 1);

                // Determine whether infection occurs

                if (probability < infection_probability) {

                    infected = true;
                    break;
                }
            }
        }

        // Store the individual's next health status

        next_status[i] = infected ? 1 : 0;
    }

    // CASE 2: Individual is Infected

    else if (current_status[i] == 1) {

        // Generate the recovery probability value

        double probability = random_value(i, day, 10, 2);

        // Check whether the individual recovers

        if (probability < recovery_probability) {
            next_status[i] = 2;
        }
        else {
            next_status[i] = 1;
        }
    }

    // CASE 3: Individual is already Recovered

    else {

        // Recovered individuals remain recovered

        next_status[i] = 2;
    }
}

// STEP 3: Main function

int main() {

    // Define epidemic simulation parameters

    const int population = 10000;
    const int initial_infected = 100;
    const int simulation_days = 30;

    const int contacts_per_person = 10;

    const double infection_probability = 0.05;
    const double recovery_probability = 0.10;

    // STEP 4: Select the first NVIDIA GPU

    CUDA_CHECK(cudaSetDevice(0));

    cudaDeviceProp device_properties;

    CUDA_CHECK(cudaGetDeviceProperties(&device_properties, 0));

    cout << "GPU DEVICE: "
         << device_properties.name << endl;

    // STEP 5: Initialize the population on the CPU

    vector<int> host_status(population, 0);

    // Initially infect the first 100 individuals

    for (int i = 0; i < initial_infected; i++) {
        host_status[i] = 1;
    }

    // STEP 6: Read the previously generated contact network

    vector<int> host_contacts(population * contacts_per_person);

    ifstream file("contacts.csv");

    if (!file.is_open()) {
        cerr << "Error: contacts.csv not found!" << endl;
        return 1;
    }

    // Skip the CSV header

    string line;
    getline(file, line);

    // Read all individual contact information

    for (int i = 0; i < population; i++) {

        if (!getline(file, line)) {
            cerr << "Error: Incomplete contact data!" << endl;
            return 1;
        }

        stringstream ss(line);
        string value;

        // Skip the Person_ID column

        getline(ss, value, ',');

        // Store the ten contact IDs in a flattened array

        for (int j = 0; j < contacts_per_person; j++) {

            if (!getline(ss, value, ',')) {
                cerr << "Error: Missing contact entry!" << endl;
                return 1;
            }

            int contact = stoi(value);

            if (contact < 0 || contact >= population) {
                cerr << "Error: Invalid contact ID!" << endl;
                return 1;
            }

            host_contacts[i * contacts_per_person + j] = contact;
        }
    }

    file.close();

    // STEP 7: Allocate memory on the GPU

    int *device_current_status;
    int *device_next_status;
    int *device_contacts;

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

    // STEP 8: Transfer population and contact data from CPU to GPU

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

    // STEP 9: Create a CSV file for storing GPU simulation results

    ofstream result_file("epidemic_results_cuda.csv");

    result_file << "Day,Susceptible,Infected,Recovered\n";

    // Record initial population distribution

    int susceptible = population - initial_infected;
    int infected = initial_infected;
    int recovered = 0;

    result_file << "0," << susceptible << ","
                << infected << "," << recovered << "\n";

    // STEP 10: Configure CUDA thread blocks

    int threads_per_block = 256;

    // Calculate the number of blocks required for 10,000 individuals

    int blocks_per_grid =
        (population + threads_per_block - 1) / threads_per_block;

    cout << "\nCUDA CONFIGURATION\n";
    cout << "Threads per block: " << threads_per_block << endl;
    cout << "Blocks per grid: " << blocks_per_grid << endl;

    // STEP 11: Start measuring the simulation loop

    auto simulation_start = chrono::high_resolution_clock::now();

    // Execute epidemic simulation for 30 days

    for (int day = 1; day <= simulation_days; day++) {

        // Launch the CUDA kernel
        // GPU threads calculate the next status of individuals.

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

        // Check whether the CUDA kernel launch was successful

        CUDA_CHECK(cudaGetLastError());

        // Wait until all GPU calculations are completed

        CUDA_CHECK(cudaDeviceSynchronize());

        // Swap the current and next-day population arrays

        int* temp = device_current_status;
        device_current_status = device_next_status;
        device_next_status = temp;

        // Transfer the updated population status back to CPU
        // for calculating daily SIR statistics.

        CUDA_CHECK(cudaMemcpy(
            host_status.data(),
            device_current_status,
            population * sizeof(int),
            cudaMemcpyDeviceToHost
        ));

        // Count susceptible, infected and recovered individuals

        susceptible = 0;
        infected = 0;
        recovered = 0;

        for (int i = 0; i < population; i++) {

            if (host_status[i] == 0)
                susceptible++;

            else if (host_status[i] == 1)
                infected++;

            else
                recovered++;
        }

        // Save daily epidemic statistics

        result_file << day << ","
                    << susceptible << ","
                    << infected << ","
                    << recovered << "\n";

        // Display daily simulation progress

        cout << "Day " << day
             << " | Susceptible: " << susceptible
             << " | Infected: " << infected
             << " | Recovered: " << recovered
             << endl;
    }

    // STEP 12: Calculate total simulation-loop execution time

    auto simulation_end = chrono::high_resolution_clock::now();

    double simulation_time =
        chrono::duration<double>(
            simulation_end - simulation_start
        ).count();

    // Close the result CSV file

    result_file.close();

    // STEP 13: Calculate total GPU execution time
    // This includes memory allocation, input transfers,
    // simulation and daily result transfers.

    auto total_end = chrono::high_resolution_clock::now();

    double total_time =
        chrono::duration<double>(
            total_end - total_start
        ).count();

    // STEP 14: Display final simulation results

    cout << "\nCUDA EPIDEMIC SIMULATION COMPLETED\n";
    cout << "----------------------------------\n";

    cout << "Population: " << population << endl;
    cout << "Simulation Days: " << simulation_days << endl;

    cout << "Final Susceptible: " << susceptible << endl;
    cout << "Final Infected: " << infected << endl;
    cout << "Final Recovered: " << recovered << endl;

    cout << fixed << setprecision(6);

    cout << "Simulation Loop Time: "
         << simulation_time << " seconds" << endl;

    cout << "Total GPU Execution Time: "
         << total_time << " seconds" << endl;

    cout << "Results saved in epidemic_results_cuda.csv"
         << endl;

    // STEP 15: Release allocated GPU memory

    CUDA_CHECK(cudaFree(device_current_status));
    CUDA_CHECK(cudaFree(device_next_status));
    CUDA_CHECK(cudaFree(device_contacts));

    return 0;
}

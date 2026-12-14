
// Create the C++ program for parallel epidemic propagation using OpenMP

// Include required header files
#include <iostream>
#include <vector>
#include <fstream>
#include <sstream>
#include <string>
#include <cstdint>
#include <chrono>
#include <omp.h>

using namespace std;

// Function to generate reproducible random values
// This same function will be used in our CUDA implementation
// so that both implementations can use identical random values.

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

    // Convert the generated integer into a value between 0 and 1
    return static_cast<double>(x) / 4294967296.0;
}

int main() {

    // STEP 1: Define epidemic simulation parameters

    const int population = 10000;
    const int initial_infected = 100;
    const int simulation_days = 30;

    const double infection_probability = 0.05;
    const double recovery_probability = 0.10;

    const int number_of_threads = 4;

    // Configure the number of OpenMP CPU threads
    omp_set_num_threads(number_of_threads);

    // STEP 2: Initialize the population health statuses
    // 0 = Susceptible
    // 1 = Infected
    // 2 = Recovered

    vector<int> current_status(population, 0);

    // Initially infect the first 100 individuals
    for (int i = 0; i < initial_infected; i++) {
        current_status[i] = 1;
    }

    // Create an array to store the next day's health statuses
    vector<int> next_status(population, 0);

    // STEP 3: Load the previously generated contact network

    vector<vector<int>> contacts(population);

    ifstream file("contacts.csv");

    if (!file.is_open()) {
        cerr << "Error: contacts.csv not found!" << endl;
        return 1;
    }

    // Skip the CSV header
    string line;
    getline(file, line);

    // Read contact information for every individual
    for (int i = 0; i < population; i++) {

        if (!getline(file, line)) {
            cerr << "Error: Incomplete contact data!" << endl;
            return 1;
        }

        stringstream ss(line);
        string value;

        // Skip the Person_ID column
        getline(ss, value, ',');

        // Read the individual's contact IDs
        while (getline(ss, value, ',')) {
            contacts[i].push_back(stoi(value));
        }
    }

    file.close();

    // STEP 4: Create a CSV file to store daily epidemic results

    ofstream result_file("epidemic_results_openmp.csv");

    result_file << "Day,Susceptible,Infected,Recovered\n";

    // Record the initial population distribution

    int susceptible = population - initial_infected;
    int infected = initial_infected;
    int recovered = 0;

    result_file << "0," << susceptible << ","
                << infected << "," << recovered << "\n";

    // STEP 5: Start measuring simulation execution time

    auto start_time = chrono::high_resolution_clock::now();

    // STEP 6: Simulate epidemic propagation over 30 days

    for (int day = 1; day <= simulation_days; day++) {

        // Parallelize the processing of individuals using OpenMP
        // Each thread calculates the next status of different individuals.

        #pragma omp parallel for schedule(static)

        for (int i = 0; i < population; i++) {

            // CASE 1: Individual is Susceptible

            if (current_status[i] == 0) {

                // Check whether any contact is currently infected

                for (int j = 0; j < (int)contacts[i].size(); j++) {

                    int contact = contacts[i][j];

                    if (current_status[contact] == 1) {

                        // Check infection probability for this contact

                        double probability =
                            random_value(i, day, j, 1);

                        if (probability < infection_probability) {

                            // Mark the individual as infected
                            next_status[i] = 1;

                            break;
                        }
                    }
                }

                // If no infection occurred, remain susceptible
                if (next_status[i] != 1) {
                    next_status[i] = 0;
                }
            }

            // CASE 2: Individual is Infected

            else if (current_status[i] == 1) {

                // Check whether the individual recovers today

                double probability =
                    random_value(i, day, 10, 2);

                if (probability < recovery_probability) {

                    next_status[i] = 2;
                }
                else {

                    // Remain infected
                    next_status[i] = 1;
                }
            }

            // CASE 3: Individual is already Recovered

            else {

                // Recovered individuals remain recovered
                next_status[i] = 2;
            }
        }

        // STEP 7: Replace previous-day states with new-day states
        // All parallel calculations have completed before this point.

        current_status.swap(next_status);

        // STEP 8: Count the population in each health category

        susceptible = 0;
        infected = 0;
        recovered = 0;

        for (int i = 0; i < population; i++) {

            if (current_status[i] == 0)
                susceptible++;

            else if (current_status[i] == 1)
                infected++;

            else
                recovered++;
        }

        // STEP 9: Save daily epidemic statistics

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

    // STEP 10: Stop measuring execution time

    auto end_time = chrono::high_resolution_clock::now();

    double execution_time =
        chrono::duration<double>(end_time - start_time).count();

    result_file.close();

    // STEP 11: Display final simulation results

    cout << "\nEPIDEMIC SIMULATION COMPLETED\n";
    cout << "-----------------------------\n";

    cout << "Population: " << population << endl;
    cout << "Simulation Days: " << simulation_days << endl;
    cout << "OpenMP Threads: " << number_of_threads << endl;

    cout << "Final Susceptible: " << susceptible << endl;
    cout << "Final Infected: " << infected << endl;
    cout << "Final Recovered: " << recovered << endl;

    cout << "Execution Time: "
         << execution_time << " seconds" << endl;

    cout << "Results saved in epidemic_results_openmp.csv"
         << endl;

    return 0;
}

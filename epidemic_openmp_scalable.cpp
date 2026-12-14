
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

// Generate deterministic random values.
// This function is identical to the original OpenMP and CUDA versions.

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

int main(int argc, char* argv[]) {

    // STEP 1: Read population size and thread count from arguments

    if (argc < 3) {
        cout << "Usage: ./epidemic_openmp_scalable population threads"
             << endl;
        return 1;
    }

    const int population = stoi(argv[1]);
    const int number_of_threads = stoi(argv[2]);

    // STEP 2: Define epidemic simulation parameters

    const int initial_infected = 100;
    const int simulation_days = 30;
    const int contacts_per_person = 10;

    const double infection_probability = 0.05;
    const double recovery_probability = 0.10;

    // Validate the population and thread count

    if (population <= initial_infected || number_of_threads <= 0) {
        cerr << "Invalid population size or thread count!" << endl;
        return 1;
    }

    // Configure OpenMP CPU threads

    omp_set_dynamic(0);
    omp_set_num_threads(number_of_threads);

    // STEP 3: Initialize the population health statuses
    // 0 = Susceptible, 1 = Infected, 2 = Recovered

    vector<int> current_status(population, 0);
    vector<int> next_status(population, 0);

    // Initially infect the first 100 individuals

    for (int i = 0; i < initial_infected; i++) {
        current_status[i] = 1;
    }

    // STEP 4: Load the corresponding contact network

    string contact_filename =
        "contacts_" + to_string(population) + ".csv";

    ifstream file(contact_filename);

    if (!file.is_open()) {
        cerr << "Error: " << contact_filename
             << " not found!" << endl;
        return 1;
    }

    // Store the contact network in a flattened array

    vector<int> contacts(population * contacts_per_person);

    string line;

    // Skip the CSV header

    getline(file, line);

    // Read contact information for every individual

    for (int i = 0; i < population; i++) {

        if (!getline(file, line)) {
            cerr << "Incomplete contact data!" << endl;
            return 1;
        }

        stringstream ss(line);
        string value;

        // Skip the Person_ID column

        getline(ss, value, ',');

        // Read the ten contact IDs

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

            contacts[i * contacts_per_person + j] = contact;
        }
    }

    file.close();

    // STEP 5: Create a separate output CSV file

    string output_filename =
        "openmp_results_" + to_string(population) + ".csv";

    ofstream result_file(output_filename);

    result_file << "Day,Susceptible,Infected,Recovered\n";

    // Record initial population distribution

    int susceptible = population - initial_infected;
    int infected = initial_infected;
    int recovered = 0;

    result_file << "0," << susceptible << ","
                << infected << "," << recovered << "\n";

    // STEP 6: Start measuring the simulation execution time

    auto start_time = chrono::high_resolution_clock::now();

    // STEP 7: Simulate epidemic propagation for 30 days

    for (int day = 1; day <= simulation_days; day++) {

        // Distribute individual processing across CPU threads

        #pragma omp parallel for schedule(static)

        for (int i = 0; i < population; i++) {

            // CASE 1: Individual is Susceptible

            if (current_status[i] == 0) {

                bool infected_today = false;

                // Check the individual's ten contacts

                for (int j = 0; j < contacts_per_person; j++) {

                    int contact =
                        contacts[i * contacts_per_person + j];

                    // Check whether the contact is infected

                    if (current_status[contact] == 1) {

                        double probability =
                            random_value(i, day, j, 1);

                        // Check whether infection occurs

                        if (probability < infection_probability) {
                            infected_today = true;
                            break;
                        }
                    }
                }

                next_status[i] = infected_today ? 1 : 0;
            }

            // CASE 2: Individual is Infected

            else if (current_status[i] == 1) {

                double probability =
                    random_value(i, day, 10, 2);

                // Check whether the individual recovers

                next_status[i] =
                    (probability < recovery_probability) ? 2 : 1;
            }

            // CASE 3: Individual is Recovered

            else {

                // Recovered individuals remain recovered

                next_status[i] = 2;
            }
        }

        // STEP 8: Update the population status for the next day

        current_status.swap(next_status);

        // STEP 9: Count the SIR population categories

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

        // STEP 10: Save daily epidemic statistics

        result_file << day << ","
                    << susceptible << ","
                    << infected << ","
                    << recovered << "\n";
    }

    // STEP 11: Calculate simulation execution time

    auto end_time = chrono::high_resolution_clock::now();

    double execution_time =
        chrono::duration<double>(end_time - start_time).count();

    result_file.close();

    // STEP 12: Display final simulation details

    cout << "\nOPENMP SCALABLE SIMULATION COMPLETED\n";
    cout << "-----------------------------------\n";

    cout << "Population: " << population << endl;
    cout << "CPU Threads: " << number_of_threads << endl;
    cout << "Simulation Days: " << simulation_days << endl;

    cout << "Final Susceptible: " << susceptible << endl;
    cout << "Final Infected: " << infected << endl;
    cout << "Final Recovered: " << recovered << endl;

    cout << "Execution Time: "
         << execution_time << " seconds" << endl;

    cout << "Results File: " << output_filename << endl;

    return 0;
}


// Include required header files
#include <iostream>
#include <vector>
#include <random>

using namespace std;

int main() {

    // STEP 1: Define the simulation input parameters

    int population = 10000;       // Total number of individuals
    int initial_infected = 100;   // Initially infected individuals

    // STEP 2: Define health status representation
    // 0 = Susceptible
    // 1 = Infected
    // 2 = Recovered

    // Create an array to store the health status of each person.
    // Initially, everyone is marked as Susceptible (0).

    vector<int> health(population, 0);

    // STEP 3: Initialize the random number generator.
    // A fixed seed (42) makes the experiment reproducible.

    mt19937 rng(42);

    // STEP 4: Assign the initial infected population.
    // For this first initialization test, we mark the first
    // 100 individuals as infected.

    for (int i = 0; i < initial_infected; i++) {
        health[i] = 1;
    }

    // STEP 5: Count the number of individuals in each category.

    int susceptible = 0;
    int infected = 0;
    int recovered = 0;

    for (int i = 0; i < population; i++) {

        if (health[i] == 0)
            susceptible++;

        else if (health[i] == 1)
            infected++;

        else
            recovered++;
    }

    // STEP 6: Display the initial population details.

    cout << "INITIAL POPULATION DETAILS" << endl;
    cout << "--------------------------" << endl;

    cout << "Total Population: " << population << endl;
    cout << "Susceptible: " << susceptible << endl;
    cout << "Infected: " << infected << endl;
    cout << "Recovered: " << recovered << endl;

    return 0;
}

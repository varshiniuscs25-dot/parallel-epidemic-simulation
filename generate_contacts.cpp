
// Include required header files
#include <iostream>
#include <vector>
#include <random>
#include <fstream>
#include <algorithm>
#include <string>

using namespace std;

int main(int argc, char* argv[]) {

    // STEP 1: Read population size from command-line arguments

    if (argc < 2) {
        cout << "Usage: ./generate_contacts population_size" << endl;
        return 1;
    }

    int population = stoi(argv[1]);

    // Define the number of contacts per individual
    const int contacts_per_person = 10;

    // Validate the population size
    if (population <= contacts_per_person) {
        cout << "Population size is too small!" << endl;
        return 1;
    }

    // STEP 2: Create a random number generator
    // Use a fixed seed for reproducible contact generation.

    mt19937 rng(42);
    uniform_int_distribution<int> dist(0, population - 1);

    // STEP 3: Create a CSV file for this population size

    string filename = "contacts_" + to_string(population) + ".csv";

    ofstream file(filename);

    if (!file.is_open()) {
        cout << "Unable to create contact file!" << endl;
        return 1;
    }

    // STEP 4: Write CSV column headings

    file << "Person_ID";

    for (int j = 1; j <= contacts_per_person; j++) {
        file << ",Contact_" << j;
    }

    file << "\n";

    // STEP 5: Generate contacts for every individual

    vector<int> person_contacts;
    person_contacts.reserve(contacts_per_person);

    for (int i = 0; i < population; i++) {

        person_contacts.clear();

        // Generate ten unique contacts for the current individual

        while (person_contacts.size() < contacts_per_person) {

            int contact = dist(rng);

            // Avoid self-contact
            if (contact == i) {
                continue;
            }

            // Avoid duplicate contacts
            if (find(person_contacts.begin(),
                     person_contacts.end(),
                     contact) == person_contacts.end()) {

                person_contacts.push_back(contact);
            }
        }

        // STEP 6: Write the individual and contacts into CSV

        file << i;

        for (int contact : person_contacts) {
            file << "," << contact;
        }

        file << "\n";
    }

    // STEP 7: Close the generated file

    file.close();

    // STEP 8: Display generation details

    cout << "\nCONTACT NETWORK GENERATED SUCCESSFULLY\n";
    cout << "--------------------------------------\n";

    cout << "Population: " << population << endl;
    cout << "Contacts Per Individual: "
         << contacts_per_person << endl;

    cout << "Total Contact Entries: "
         << population * contacts_per_person << endl;

    cout << "Generated File: " << filename << endl;

    return 0;
}

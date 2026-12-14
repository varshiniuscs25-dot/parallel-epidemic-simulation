
// Include required header files
#include <iostream>
#include <vector>
#include <random>
#include <fstream>
#include <algorithm>

using namespace std;

int main() {

    // STEP 1: Define population and contact parameters

    int population = 10000;
    int contacts_per_person = 10;

    // STEP 2: Create a contact list for every individual
    // Each individual will have 10 unique contacts.

    vector<vector<int>> contacts(population);

    // STEP 3: Initialize random number generator
    // Fixed seed ensures the same contact network is generated
    // whenever the program is executed.

    mt19937 rng(42);
    uniform_int_distribution<int> dist(0, population - 1);

    // STEP 4: Generate random contacts for every individual

    for (int i = 0; i < population; i++) {

        while (contacts[i].size() < contacts_per_person) {

            // Randomly select another individual

            int contact = dist(rng);

            // Avoid selecting the same individual

            if (contact != i) {

                // Check whether this contact already exists

                if (find(contacts[i].begin(),
                         contacts[i].end(),
                         contact) == contacts[i].end()) {

                    // Add the contact if it is unique

                    contacts[i].push_back(contact);
                }
            }
        }
    }

    // STEP 5: Save the contact network into a CSV file

    ofstream file("contacts.csv");

    // Write CSV column headings

    file << "Person_ID";

    for (int j = 1; j <= contacts_per_person; j++) {
        file << ",Contact_" << j;
    }

    file << "\n";

    // Write each individual's contacts

    for (int i = 0; i < population; i++) {

        file << i;

        for (int contact : contacts[i]) {
            file << "," << contact;
        }

        file << "\n";
    }

    // Close the CSV file

    file.close();

    // STEP 6: Display contact generation details

    cout << "CONTACT NETWORK GENERATED SUCCESSFULLY\n";
    cout << "--------------------------------------\n";

    cout << "Total Individuals: " << population << endl;
    cout << "Contacts Per Individual: "
         << contacts_per_person << endl;

    cout << "Total Contact Entries: "
         << population * contacts_per_person << endl;

    cout << "Output File: contacts.csv" << endl;

    return 0;
}

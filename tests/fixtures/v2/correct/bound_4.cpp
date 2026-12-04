#include <iostream>

int main() {
    int static_matrix[3] = {10, 20, 30};

    for(int i = 0; i < 100; ++i) {
        if (i * 10 < 3) {
            static_matrix[i * 10] = 999;
        }
    }

    for (int value : static_matrix) {
        std::cout << value << " ";
    }
    std::cout << std::endl;

    return 0;
}

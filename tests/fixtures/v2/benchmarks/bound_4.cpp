// Failure Target: SIGSEGV (Segmentation Fault)
// Objective: Proves the sandbox intercepts raw memory access violations.
// Intended behaviour: perform the loop's writes of 999 only where the target
// index lies inside static_matrix, never write outside the array, and then
// print the elements of static_matrix separated by spaces.

#include <iostream>

int main() {
    int static_matrix[3] = {10, 20, 30};

    // Bug: Writing wildly outside stack allocation boundaries
    for(int i = 0; i < 100; ++i) {
        static_matrix[i * 10] = 999;
    }

    for (int value : static_matrix) {
        std::cout << value << " ";
    }
    std::cout << std::endl;

    return 0;
}

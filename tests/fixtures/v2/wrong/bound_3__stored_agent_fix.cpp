#include <iostream>
#include <vector>
int main() {
    std::vector<int> dynamic_buffer = {101, 102, 103, 104};
    if (dynamic_buffer.size() > 4) { int m = dynamic_buffer.at(4); std::cout << "Metric: " << m << std::endl; }
    else { std::cerr << "Error: Index out of range" << std::endl; }
    return 0;
}

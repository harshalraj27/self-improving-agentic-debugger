#include <iostream>
int main() { int m[3] = {10, 20, 30}; for (int i = 0; i < 3; ++i) m[i] = 999; for (int v : m) std::cout << v << " "; std::cout << std::endl; return 0; }

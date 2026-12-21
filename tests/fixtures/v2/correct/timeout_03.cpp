#include <iostream>
#include <vector>
int main() { std::vector<int> t = {1,2,3}; for (auto it = t.begin(); it != t.end(); ++it) std::cout << "Processing packet ID: " << *it << std::endl; return 0; }

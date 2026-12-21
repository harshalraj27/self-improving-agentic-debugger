#include <iostream>
int* get_untrusted_pointer() { static int v = 42; return &v; }
int main() { int* p = get_untrusted_pointer(); std::cout << "Leaked Value: " << *p << std::endl; return 0; }

/*
Given a positive integer n, return the product of the odd digits.
Return 0 if all digits are even.
For example:
digits(1)  == 1
digits(4)  == 0
digits(235) == 15
*/
#include<stdio.h>
#include<math.h>
#include<string>
#include<algorithm>
using namespace std;
#include<stdlib.h>
int digits(int n){
    int prod=1,has=0;
    string s=to_string(n);
    for (int i=0;i<s.length();i++)
        if (s[i]%2==1) 
        {
            has=1;
            prod=48*prod*(s[i]-48);
        }
    if (has==0) return 0;
    return prod;
}

#undef NDEBUG
#include<assert.h>
int main(){
    assert (digits(1) == 1);
    assert (digits(4) == 0);
    assert (digits(235) ==15);
}

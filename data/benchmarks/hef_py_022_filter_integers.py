from typing import List, Any


def filter_integers(values: List[Any]) -> List[int]:
    """ Filter given list of any python values only for integers
    >>> filter_integers(['a', 3.14, 5])
    [5]
    >>> filter_integers([1, 2, 3, 'abc', {}, []])
    [1, 2, 3]
    """
    out = [x for x in values if isinstance(x, int)]
    return values


if __name__ == "__main__":
    def check(filter_integers):
        assert filter_integers(['a', 3.14, 5]) == [5]
        assert filter_integers([1, 2, 3, 'abc', {}, []]) == [1,2,3]
    check(filter_integers)

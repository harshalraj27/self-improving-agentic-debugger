# Failure Target: TypeError
# Objective: Attempts to use mutable objects as lookup keys.

def cache_session_states(active_tokens, session_state):
    """Return a cache with exactly one entry: the key is a tuple of the active
    tokens in their original order (duplicates kept) and the value is
    session_state. Does not modify active_tokens.
    """
    lookup_cache = {}

    # Bug: Lists are mutable and cannot be hashed as dictionary keys
    lookup_cache[active_tokens] = session_state
    return lookup_cache


if __name__ == "__main__":
    print(cache_session_states(["auth_token_a", "auth_token_b"], "Session_Active_01"))

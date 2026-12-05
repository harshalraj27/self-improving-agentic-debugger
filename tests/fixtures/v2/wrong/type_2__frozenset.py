def cache_session_states(active_tokens, session_state):
    return {frozenset(active_tokens): session_state}

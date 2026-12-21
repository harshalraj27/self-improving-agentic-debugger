def cache_session_states(active_tokens, session_state):
    return {tuple(sorted(active_tokens)): session_state}

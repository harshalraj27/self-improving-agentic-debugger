def cache_session_states(active_tokens, session_state):
    return {tuple(dict.fromkeys(active_tokens)): session_state}

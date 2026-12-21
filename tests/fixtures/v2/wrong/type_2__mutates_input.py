def cache_session_states(active_tokens, session_state):
    key = tuple(active_tokens)
    active_tokens.clear()
    return {key: session_state}

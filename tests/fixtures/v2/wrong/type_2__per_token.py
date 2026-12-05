def cache_session_states(active_tokens, session_state):
    return {t: session_state for t in active_tokens}

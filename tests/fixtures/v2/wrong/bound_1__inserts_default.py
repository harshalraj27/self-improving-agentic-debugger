def process_config(user_profile):
    s = user_profile["metadata"]["settings"]
    s.setdefault("permissions", {})
    return s["permissions"].get("admin_level")

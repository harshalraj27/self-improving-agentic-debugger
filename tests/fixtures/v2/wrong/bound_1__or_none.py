def process_config(user_profile):
    return user_profile["metadata"]["settings"].get("permissions", {}).get("admin_level") or None

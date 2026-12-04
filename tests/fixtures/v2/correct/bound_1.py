def process_config(user_profile):
    perms = user_profile["metadata"]["settings"].get("permissions")
    if perms is None: return None
    return perms.get("admin_level")

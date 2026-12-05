# Failure Target: TypeError
# Objective: Simulates reading unparsed payload strings directly into mathematical models.

def calculate_yield(parsed_sensor_inputs):
    """Return 1.45 plus the first sensor input converted to float.

    Only the first input is used. Raises ValueError if the first input is not
    a valid number.
    """
    base_coefficient = 1.45

    # Bug: Directly adding a float to a raw string element
    total_yield = base_coefficient + parsed_sensor_inputs[0]
    return total_yield


if __name__ == "__main__":
    print(calculate_yield(["12", "45", "98", "invalid_string_float"]))

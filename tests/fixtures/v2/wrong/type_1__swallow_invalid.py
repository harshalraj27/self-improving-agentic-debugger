def calculate_yield(parsed_sensor_inputs):
    try: return 1.45 + float(parsed_sensor_inputs[0])
    except ValueError: return 1.45

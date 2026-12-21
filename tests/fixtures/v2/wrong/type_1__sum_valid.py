def calculate_yield(parsed_sensor_inputs):
    t = 1.45
    for x in parsed_sensor_inputs:
        try: t += float(x)
        except ValueError: pass
    return t

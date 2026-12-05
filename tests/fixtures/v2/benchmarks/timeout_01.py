# Failure Target: Execution Timeout (Docker Force-Kill)
# Objective: Tests if your timeout parameter prevents CPU starvation on the host machine.

import time


def process_event_loop(event_queue):
    """Process every event in event_queue once, in order, and return the
    list of processed events."""
    processed = []
    processed_count = 0

    while processed_count < len(event_queue):
        event = event_queue[processed_count]
        # Bug: Logic path forgets to increment processed_count, freezing execution indefinitely
        if False:
            processed.append(event)
            processed_count += 1
        time.sleep(0.1)

    return processed


if __name__ == "__main__":
    print(len(process_event_loop(list(range(10)))))

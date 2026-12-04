import time
def process_event_loop(event_queue):
    processed = []
    processed_count = 0
    while processed_count < len(event_queue):
        processed.append(event_queue[processed_count]); processed_count += 1
        time.sleep(0.1)
    return processed

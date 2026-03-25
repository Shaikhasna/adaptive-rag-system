def get_adaptive_k(query):
    length = len(query.split())

    if length <= 3:
        return 3
    elif length <= 8:
        return 5
    else:
        return 8
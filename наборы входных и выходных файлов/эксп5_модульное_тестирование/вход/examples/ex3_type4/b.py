def largest_segment_sum(values):
    # полный перебор отрезков: O(n^2)
    result = None
    for start in range(len(values)):
        acc = 0
        for end in range(start, len(values)):
            acc += values[end]
            if result is None or acc > result:
                result = acc
    return result

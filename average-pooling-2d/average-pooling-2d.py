def average_pooling_2d(X: list, pool_size: int) -> list:
    """
    Returns non-overlapping average-pooled windows.
    """
    rows = len(X)
    cols = len(X[0])

    output = []

    for i in range(0,rows -pool_size +1,pool_size):
        row = []

        for j in range(0,cols-pool_size+1,pool_size):
            total = 0
            for m in range(pool_size):
                for n in range(pool_size):
                    total += X[i+m][j+n] 

            average = total / (pool_size*pool_size)
            row.append(average)

        output.append(row)
    return output

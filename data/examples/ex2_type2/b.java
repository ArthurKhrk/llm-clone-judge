// сортировка пузырьком (переименованы идентификаторы)
public static void sortValues(int[] data) {
    int size = data.length;
    for (int p = 0; p < size - 1; p++) {
        for (int q = 0; q < size - p - 1; q++) {
            if (data[q] > data[q + 1]) {
                int swap = data[q];
                data[q] = data[q + 1];
                data[q + 1] = swap;
            }
        }
    }
}

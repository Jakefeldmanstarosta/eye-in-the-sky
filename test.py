import numpy as np

nums = np.array([-2, 2, 3, -4, 5, -6])  # [-2,2,3,-4,5,-6]
mask = nums > 0  # [False  True  True False  True False]
positives = nums[mask]  # [2 3 5]

mask2 = positives > 4  # [False False  True]
over_four_positives = positives[mask2]  # [5]

first_full = np.zeros(3)  # [0 0 0]
first_full[mask2] = over_four_positives  # [0 0 5]

second_full = np.zeros(6)  # [0 0 0 0 0 0]
second_full[mask] = first_full
print(second_full)

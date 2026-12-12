# Prints a 3x3 square of dots with a hole in the middle
for i in range(3):
    if i == 0 or i == 2:
        print("." * 3)
    elif i == 1:
        print(". .")

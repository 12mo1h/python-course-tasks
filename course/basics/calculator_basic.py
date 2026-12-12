# mohamed ashraf salah
#Custom Calculator


def calculator(a, b, operation):
    if operation == "add":
        return a + b
    elif operation == "subtract":
        return a - b
    elif operation == "multiply":
        return a * b
    elif operation == "divide":
        if b != 0:
            return a / b
        else:
            return "Error: Division by zero"
    else:
        return "Error: Invalid operation"


if __name__ == "__main__":
    print(calculator(10, 5, "add"))       # 15
    print(calculator(10, 5, "divide"))    # 2.0
    print(calculator(10, 0, "divide"))    # Error: Division by zero

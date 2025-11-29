from langchain.tools import tool

@tool
def calculator_tool(expression: str) -> float:
    """Safe calculator for mathematical operations"""
    try:
        return eval(expression, {"__builtins__": {}}, {})
    except:
        return "Invalid expression"
    

if __name__ == "__main__":
    print(calculator_tool.invoke("2*8"))
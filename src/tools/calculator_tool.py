import ast
import operator

from langchain.tools import tool

_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _evaluate(node: ast.AST) -> float:
    # floats only, so a huge power overflows at once instead of hanging on big integers
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.operand))
    raise ValueError("unsupported expression")


@tool
def calculator_tool(expression: str) -> float | str:
    """Calculator for + - * / ** and parentheses."""
    try:
        if len(expression) > 200:
            raise ValueError("expression too long")
        result = _evaluate(ast.parse(expression, mode="eval").body)
        return result if isinstance(result, float) else "Invalid expression"
    except (SyntaxError, ValueError, ArithmeticError):
        return "Invalid expression"


if __name__ == "__main__":
    print(calculator_tool.invoke("2*8"))
